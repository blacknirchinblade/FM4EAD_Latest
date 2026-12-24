"""Comprehensive evaluation framework for LLM energy anomaly detection"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, roc_auc_score, average_precision_score
from sklearn.metrics import confusion_matrix
import logging

class Evaluator:
    """Comprehensive evaluation framework for LLM energy anomaly detection"""
    
    def __init__(self, results_dir: Path, logger: Optional[logging.Logger] = None):
        self.results_dir = results_dir
        self.logger = logger or logging.getLogger(__name__)
        self.metrics_dir = results_dir / 'metrics'
        self.predictions_dir = results_dir / 'predictions' 
        self.viz_dir = results_dir / 'visualizations'
        
        # Create directories
        self.metrics_dir.mkdir(exist_ok=True)
        self.predictions_dir.mkdir(exist_ok=True)
        self.viz_dir.mkdir(exist_ok=True)
        
        self.results = []
    
    def calculate_metrics(self, true_labels: List[int], predictions: List[int], window_size: int = 5) -> Dict[str, float]:
        """Calculate comprehensive metrics with robust error handling including Range-F"""
        # Ensure equal length
        min_len = min(len(true_labels), len(predictions))
        y_true = true_labels[:min_len]
        y_pred = predictions[:min_len]
            
        metrics = {}
            
        try:
            # Calculate standard metrics with proper error handling
            metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
            metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
            metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
                
            # Calculate Range-F metric
            range_f_score = self.calculate_range_f_score(y_true, y_pred, window_size)
            metrics['range_f_score'] = range_f_score
                
            # ROC AUC calculation
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_pred)
            except ValueError:
                # Handle case where only one class is present
                metrics['roc_auc'] = 0.5  # Random classifier level
                
            # Average precision calculation
            try:
                # Compute average precision (scikit-learn may not accept zero_division)
                metrics['avg_precision'] = average_precision_score(y_true, y_pred)
            except Exception:
                # Handle any failure (e.g., single-class) gracefully
                metrics['avg_precision'] = 0.0
                
            # Confusion matrix metrics
            try:
                cm = confusion_matrix(y_true, y_pred)
                if cm.shape == (2, 2):
                    tn, fp, fn, tp = cm.ravel()
                    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
                    metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
                    metrics['false_negative_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0
                    # Add true positive and true negative counts
                    metrics['true_positives'] = tp
                    metrics['false_positives'] = fp
                    metrics['true_negatives'] = tn
                    metrics['false_negatives'] = fn
                else:
                    metrics['specificity'] = 0
                    metrics['false_positive_rate'] = 0
                    metrics['false_negative_rate'] = 0
                    metrics['true_positives'] = 0
                    metrics['false_positives'] = 0
                    metrics['true_negatives'] = 0
                    metrics['false_negatives'] = 0
            except Exception:
                self.logger.warning("Could not compute confusion matrix metrics")
                metrics['specificity'] = 0
                metrics['false_positive_rate'] = 0
                metrics['false_negative_rate'] = 0
                metrics['true_positives'] = 0
                metrics['false_positives'] = 0
                metrics['true_negatives'] = 0
                metrics['false_negatives'] = 0
        
        except Exception as e:
            self.logger.error(f"Error calculating metrics: {str(e)}")
            metrics = {
                'precision': 0.0, 'recall': 0.0, 'f1_score': 0.0, 'accuracy': 0.0,
                'range_f_score': 0.0, 'roc_auc': 0.0, 'avg_precision': 0.0,
                'specificity': 0.0, 'false_positive_rate': 0.0, 'false_negative_rate': 0.0,
                'true_positives': 0, 'false_positives': 0, 'true_negatives': 0, 'false_negatives': 0
            }
            
        return metrics
        
    def calculate_range_f_score(self, y_true: List[int], y_pred: List[int], window_size: int = 5) -> float:
        """
        Calculate Range-F score as described in the papers.
        Range-F considers an anomaly detection as correct if it falls within a certain
        window (range) of the true anomaly position.
            
        Args:
            y_true: True labels
            y_pred: Predicted labels
            window_size: Size of the window to consider for matching (default 5)
                
        Returns:
            Range-F score
        """
        if not y_true or not y_pred:
            return 0.0
            
        # Find true anomaly positions (where label is 1)
        true_anomaly_positions = [i for i, val in enumerate(y_true) if val == 1]
        pred_anomaly_positions = [i for i, val in enumerate(y_pred) if val == 1]
            
        if not true_anomaly_positions and not pred_anomaly_positions:
            return 1.0  # Perfect match when both are empty
        if not true_anomaly_positions or not pred_anomaly_positions:
            return 0.0  # No match if one is empty and other is not
            
        # Calculate true positives: predicted anomalies that are close to true anomalies
        true_positives = 0
        matched_true_anomalies = set()
            
        for pred_pos in pred_anomaly_positions:
            # Check if this predicted anomaly is within window_size of any true anomaly
            for true_pos in true_anomaly_positions:
                if abs(pred_pos - true_pos) <= window_size // 2:
                    if true_pos not in matched_true_anomalies:
                        true_positives += 1
                        matched_true_anomalies.add(true_pos)
                        break  # Each true anomaly can only match one prediction
            
        # Calculate false positives: predicted anomalies not close to any true anomaly
        false_positives = len(pred_anomaly_positions) - true_positives
            
        # Calculate false negatives: true anomalies not close to any predicted anomaly
        false_negatives = len(true_anomaly_positions) - len(matched_true_anomalies)
            
        # Calculate precision and recall for Range-F
        range_precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        range_recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
            
        # Calculate Range-F score
        range_f_score = 2 * (range_precision * range_recall) / (range_precision + range_recall) if (range_precision + range_recall) > 0 else 0
            
        return range_f_score
    
    def save_results(self, results_df: pd.DataFrame, experiment_name: str):
        """Save results to file with full precision"""
        timestamp = int(pd.Timestamp.now().timestamp())
        filename = f"{experiment_name}_results_{timestamp}.csv"
        filepath = self.results_dir / filename
        results_df.to_csv(filepath, index=False)
        self.logger.info(f"Results saved to {filepath}")
    
    def create_comprehensive_analysis(self, results_df: pd.DataFrame):
        """Create comprehensive analysis and visualizations"""
        if results_df.empty:
            self.logger.warning("No results to analyze")
            return
        
        # Create figure with subplots
        fig, axes = plt.subplots(3, 4, figsize=(24, 18))
        
        # 1. Performance by category count and model
        if 'category_count' in results_df.columns and 'model_name' in results_df.columns:
            pivot_f1 = results_df.pivot_table(
                values='f1_score', 
                index='category_count', 
                columns='model_name', 
                aggfunc='mean'
            )
            sns.heatmap(pivot_f1, annot=True, cmap='viridis', ax=axes[0,0])
            axes[0,0].set_title('F1 Score by Category Count and Model')
        
        # 2. Inference time by window size and model
        if 'window_size_name' in results_df.columns and 'model_name' in results_df.columns:
            sns.boxplot(data=results_df, x='window_size_name', y='avg_inference_time', 
                       hue='model_name', ax=axes[0,1])
            axes[0,1].set_title('Inference Time by Window Size and Model')
            axes[0,1].tick_params(axis='x', rotation=45)
        
        # 3. Performance by window size
        if 'window_size_name' in results_df.columns and 'model_name' in results_df.columns:
            sns.boxplot(data=results_df, x='window_size_name', y='f1_score', 
                       hue='model_name', ax=axes[0,2])
            axes[0,2].set_title('F1 Score by Window Size and Model')
            axes[0,2].tick_params(axis='x', rotation=45)
        
        # 4. Range-F Score by window size
        if 'window_size_name' in results_df.columns and 'model_name' in results_df.columns and 'range_f_score' in results_df.columns:
            sns.boxplot(data=results_df, x='window_size_name', y='range_f_score', 
                       hue='model_name', ax=axes[1,2])
            axes[1,2].set_title('Range-F Score by Window Size and Model')
            axes[1,2].tick_params(axis='x', rotation=45)
        
        # 4. Precision vs Recall scatter
        if 'precision' in results_df.columns and 'recall' in results_df.columns:
            sns.scatterplot(data=results_df, x='precision', y='recall', 
                           hue='model_name', size='avg_inference_time', 
                           sizes=(20, 200), alpha=0.7, ax=axes[1,0])
            axes[1,0].set_title('Precision vs Recall (bubble size = inference time)')
            axes[1,0].plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random')
            axes[1,0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 5. F1 vs Range-F comparison
        if 'f1_score' in results_df.columns and 'range_f_score' in results_df.columns:
            sns.scatterplot(data=results_df, x='f1_score', y='range_f_score', 
                           hue='model_name', size='avg_inference_time', 
                           sizes=(20, 200), alpha=0.7, ax=axes[1,1])
            axes[1,1].set_title('F1 Score vs Range-F Score (bubble size = inference time)')
            axes[1,1].plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Perfect Correlation')
            axes[1,1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 6. Success rate by model
        if 'model_name' in results_df.columns and 'success' in results_df.columns:
            success_rate = results_df.groupby(['model_name'])['success'].mean()
            success_rate.plot(kind='bar', ax=axes[0,3])
            axes[0,3].set_title('Success Rate by Model')
            axes[0,3].set_ylabel('Success Rate')
            axes[0,3].set_ylim(0, 1)
            axes[0,3].tick_params(axis='x', rotation=45)
        
        # 7. Category impact analysis
        if 'category_combination' in results_df.columns:
            category_impact = results_df.groupby('category_combination')['f1_score'].mean().sort_values(ascending=False)
            axes[2,0].barh(range(len(category_impact)), category_impact.values)
            axes[2,0].set_yticks(range(len(category_impact)))
            axes[2,0].set_yticklabels([cat for cat in category_impact.index], fontsize=8)
            axes[2,0].set_title('Average F1 Score by Category Combination')
            axes[2,0].set_xlabel('F1 Score')
        
        # 8. Range-F Category impact analysis
        if 'category_combination' in results_df.columns and 'range_f_score' in results_df.columns:
            range_f_impact = results_df.groupby('category_combination')['range_f_score'].mean().sort_values(ascending=False)
            axes[2,1].barh(range(len(range_f_impact)), range_f_impact.values)
            axes[2,1].set_yticks(range(len(range_f_impact)))
            axes[2,1].set_yticklabels([cat for cat in range_f_impact.index], fontsize=8)
            axes[2,1].set_title('Average Range-F Score by Category Combination')
            axes[2,1].set_xlabel('Range-F Score')
        
        # 9. Inference time distribution
        if 'avg_inference_time' in results_df.columns:
            axes[2,2].hist(results_df['avg_inference_time'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            axes[2,2].set_title('Distribution of Average Inference Time')
            axes[2,2].set_xlabel('Average Inference Time (seconds)')
            axes[2,2].set_ylabel('Frequency')
        
        # 10. Range-F vs F1 correlation
        if 'f1_score' in results_df.columns and 'range_f_score' in results_df.columns:
            axes[2,3].scatter(results_df['f1_score'], results_df['range_f_score'], alpha=0.6)
            axes[2,3].plot([0, 1], [0, 1], 'r--', alpha=0.3, label='Perfect Correlation')
            axes[2,3].set_xlabel('F1 Score')
            axes[2,3].set_ylabel('Range-F Score')
            axes[2,3].set_title('F1 Score vs Range-F Score Correlation')
            axes[2,3].legend()
            
        # Adjust layout to accommodate new plots
        plt.tight_layout(pad=2.0)
        
        plt.tight_layout()
        plt.savefig(self.viz_dir / 'comprehensive_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info("Comprehensive analysis visualizations created")
    
    def generate_report(self, results_df: pd.DataFrame) -> str:
        """Generate comprehensive report with full precision values"""
        report = []
        report.append("# LLM Energy Anomaly Detection - Comprehensive Report")
        report.append(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Overall statistics - PRESERVE FULL PRECISION
        report.append("## Overall Statistics")
        report.append(f"- Total experiments: {len(results_df)}")
        report.append(f"- Successful experiments: {results_df['success'].sum()}")
        report.append(f"- Success rate: {results_df['success'].mean()}")
        report.append(f"- Average F1 score: {results_df['f1_score'].mean()}")
        report.append(f"- Average Range-F score: {results_df['range_f_score'].mean()}")
        report.append(f"- Average precision: {results_df['precision'].mean()}")
        report.append(f"- Average recall: {results_df['recall'].mean()}")
        report.append(f"- Average inference time: {results_df['avg_inference_time'].mean()}s")
        report.append(f"- Total inference time: {results_df['total_inference_time'].sum()}s")
        report.append("")
        
        # Model performance comparison - PRESERVE FULL PRECISION
        if 'model_name' in results_df.columns:
            report.append("## Model Performance Comparison")
            model_perf = results_df.groupby(['model_name', 'model_type']).agg({
                'f1_score': ['mean', 'std', 'count'],
                'range_f_score': ['mean', 'std'],  # Add Range-F metrics
                'precision': 'mean',
                'recall': 'mean', 
                'accuracy': 'mean',
                'avg_inference_time': 'mean',
                'success': 'mean'
            })
            # Flatten multi-index columns
            model_perf.columns = ['_'.join(col).strip() for col in model_perf.columns.values]
            model_perf.reset_index(inplace=True)
            # Round to 6 decimal places to preserve precision
            model_perf = model_perf.round(6)
            report.append(model_perf.to_markdown(index=False))
            report.append("")
        
        # Best performing configurations - PRESERVE FULL PRECISION
        if not results_df.empty:
            report.append("## Top 10 Best Performing Configurations (by F1 Score)")
            top_configs = results_df.nlargest(10, 'f1_score')[[
                'model_name', 'window_size_name', 'category_combination', 'f1_score', 
                'range_f_score', 'precision', 'recall', 'avg_inference_time'
            ]]
            # Round to 6 decimal places
            top_configs = top_configs.round({'f1_score': 6, 'range_f_score': 6, 'precision': 6, 'recall': 6, 'avg_inference_time': 6})
            report.append(top_configs.to_markdown(index=False))
            report.append("")
            
            # Top 10 best performing configurations by Range-F score
            report.append("## Top 10 Best Performing Configurations (by Range-F Score)")
            top_configs_range_f = results_df.nlargest(10, 'range_f_score')[[
                'model_name', 'window_size_name', 'category_combination', 'f1_score', 
                'range_f_score', 'precision', 'recall', 'avg_inference_time'
            ]]
            # Round to 6 decimal places
            top_configs_range_f = top_configs_range_f.round({'f1_score': 6, 'range_f_score': 6, 'precision': 6, 'recall': 6, 'avg_inference_time': 6})
            report.append(top_configs_range_f.to_markdown(index=False))
            report.append("")
        
        # Category impact analysis - PRESERVE FULL PRECISION
        if 'category_combination' in results_df.columns:
            report.append("## Category Impact Analysis")
            category_impact = results_df.groupby('category_combination').agg({
                'f1_score': ['mean', 'std', 'count'],
                'range_f_score': ['mean', 'std'],  # Add Range-F metrics
                'precision': 'mean',
                'recall': 'mean',
                'avg_inference_time': 'mean'
            })
            # Flatten multi-index columns
            category_impact.columns = ['_'.join(col).strip() for col in category_impact.columns.values]
            category_impact.reset_index(inplace=True)
            category_impact_sorted = category_impact.sort_values('f1_score_mean', ascending=False)
            # Round to 6 decimal places
            category_impact_sorted = category_impact_sorted.round(6)
            report.append(category_impact_sorted.head(15).to_markdown(index=False))
            
            report.append("")
            report.append("## Category Impact Analysis (by Range-F Score)")
            category_impact_range_f_sorted = category_impact.sort_values('range_f_score_mean', ascending=False)
            # Round to 6 decimal places
            category_impact_range_f_sorted = category_impact_range_f_sorted.round(6)
            report.append(category_impact_range_f_sorted.head(15).to_markdown(index=False))
        
        return "\n".join(report)
    
    def save_report(self, results_df: pd.DataFrame):
        """Save comprehensive report with full precision"""
        report = self.generate_report(results_df)
        report_path = self.results_dir / 'comprehensive_report.md'
        
        with open(report_path, 'w') as f:
            f.write(report)
        
        self.logger.info(f"Report saved to {report_path}")