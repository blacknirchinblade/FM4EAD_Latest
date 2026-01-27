#!/bin/bash
################################################################################
# RUN FULL LLM EXPERIMENT
# Time Series Anomaly Detection using LLaMA 3.1:8B
#
# This script runs the complete LLM experiment:
# - 406 buildings
# - 16 feature combinations
# - 2 prompt techniques (base, chain-of-thought)
# - ALL windows per building (complete analysis)
#
# After completion, generates publication-ready results:
# - Summary tables (LaTeX and CSV)
# - Ablation study analysis
# - Performance visualizations
################################################################################

set -e

cd "$(dirname "$0")"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'
PURPLE='\033[0;35m'
BOLD='\033[1m'
NC='\033[0m'

# Configuration
MODEL="llama3.1:8b"
NUM_INSTANCES=2
WORKERS_PER_INSTANCE=12
TOTAL_WORKERS=$((NUM_INSTANCES * WORKERS_PER_INSTANCE))
OUTPUT_DIR="experiments/01_llm_experiments/results/optimized_llm"
PUBLICATION_DIR="publication/outputs"

echo ""
echo -e "${CYAN}════════════════════════════════════════════════════════════════${NC}"
echo -e "${CYAN}        LLM ANOMALY DETECTION - FULL EXPERIMENT${NC}"
echo -e "${CYAN}════════════════════════════════════════════════════════════════${NC}"
echo ""
echo -e "${GREEN}Configuration:${NC}"
echo -e "  • Model: ${CYAN}${MODEL}${NC}"
echo -e "  • Buildings: ${CYAN}406${NC} (all)"
echo -e "  • Feature Combinations: ${CYAN}16${NC}"
echo -e "  • Prompt Techniques: ${CYAN}2${NC} (base, chain-of-thought)"
echo -e "  • Total Tests: ${CYAN}32${NC} (16 combinations × 2 techniques)"
echo -e "  • Windows: ${CYAN}ALL${NC} (complete analysis per building)"
echo ""
echo -e "${GREEN}Parallelism:${NC}"
echo -e "  • Ollama Instances: ${CYAN}${NUM_INSTANCES}${NC} (ports 11434-$((11434 + NUM_INSTANCES - 1)))"
echo -e "  • Workers per Instance: ${CYAN}${WORKERS_PER_INSTANCE}${NC}"
echo -e "  • Total Parallel Workers: ${CYAN}${TOTAL_WORKERS}${NC}"
echo ""
echo -e "${YELLOW}Expected Runtime: 2-4 hours (depends on GPU)${NC}"
echo ""

# Check Ollama instances
echo -e "${CYAN}Checking Ollama instances...${NC}"
INSTANCES_READY=0
for PORT in $(seq 11434 $((11434 + NUM_INSTANCES - 1))); do
    if curl -s http://localhost:${PORT}/api/tags >/dev/null 2>&1; then
        MODELS=$(curl -s http://localhost:${PORT}/api/tags | python3 -c "import json,sys; d=json.load(sys.stdin); print(','.join([m['name'] for m in d.get('models',[])]))" 2>/dev/null || echo "unknown")
        echo -e "  Port ${PORT}: ${GREEN}✓${NC} Running (models: ${MODELS})"
        INSTANCES_READY=$((INSTANCES_READY + 1))
    else
        echo -e "  Port ${PORT}: ${RED}✗${NC} Not running"
    fi
done
echo ""

if [ $INSTANCES_READY -lt $NUM_INSTANCES ]; then
    echo ""
    echo -e "${RED}⚠  Only ${INSTANCES_READY}/${NUM_INSTANCES} Ollama instances running!${NC}"
    echo ""
    echo "Start missing instances with:"
    for PORT in $(seq 11434 $((11434 + NUM_INSTANCES - 1))); do
        if ! curl -s http://localhost:${PORT}/api/tags >/dev/null 2>&1; then
            echo "  OLLAMA_HOST=127.0.0.1:${PORT} OLLAMA_NUM_PARALLEL=12 ollama serve &"
        fi
    done
    echo ""
    read -p "Continue anyway? (y/n): " continue_anyway
    if [ "$continue_anyway" != "y" ]; then
        exit 1
    fi
fi

# Pre-load model on all instances
echo ""
echo -e "${CYAN}Pre-loading ${MODEL} on all instances...${NC}"
for PORT in $(seq 11434 $((11434 + NUM_INSTANCES - 1))); do
    if curl -s http://localhost:${PORT}/api/tags >/dev/null 2>&1; then
        echo -n "  Port ${PORT}: Loading..."
        curl -s http://localhost:${PORT}/api/generate -d "{\"model\": \"${MODEL}\", \"prompt\": \"hi\", \"stream\": false}" > /dev/null
        echo -e " ${GREEN}✓${NC}"
    fi
done

# Check GPU memory
echo ""
echo -e "${CYAN}GPU Memory:${NC}"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "  Unable to query GPU"
echo ""

# Check if already running
if pgrep -f "01_llm_experiments/run_optimized_llm_experiments.py" > /dev/null; then
    echo -e "${RED}⚠  LLM experiment is already running!${NC}"
    echo ""
    PID=$(pgrep -f "01_llm_experiments/run_optimized_llm_experiments.py" | head -1)
    RUNTIME=$(ps -p $PID -o etime= 2>/dev/null | xargs)
    echo "  PID: $PID"
    echo "  Runtime: $RUNTIME"
    echo ""
    read -p "Stop and restart? (y/n): " restart
    if [ "$restart" = "y" ]; then
        pkill -f "01_llm_experiments/run_optimized_llm_experiments.py"
        sleep 3
        echo "Stopped existing experiment"
    else
        echo ""
        echo "To monitor: tail -f experiments/01_llm_experiments/llm_experiment.log"
        exit 0
    fi
fi

echo -e "${CYAN}════════════════════════════════════════════════════════════════${NC}"
echo ""
read -p "Start LLM experiment? (y/n): " start

if [ "$start" != "y" ]; then
    echo "Cancelled."
    exit 0
fi

echo ""
echo -e "${GREEN}Starting experiment...${NC}"
echo ""

# Create output directories
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${PUBLICATION_DIR}"

# Navigate to experiment directory and run
cd experiments/01_llm_experiments

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Run experiment
python run_optimized_llm_experiments.py \
    --model "${MODEL}" \
    --num_instances ${NUM_INSTANCES} \
    --workers_per_instance ${WORKERS_PER_INSTANCE} \
    --output_dir results/optimized_llm

EXPERIMENT_STATUS=$?

cd ../..

if [ $EXPERIMENT_STATUS -ne 0 ]; then
    echo ""
    echo -e "${RED}✗ Experiment failed with exit code ${EXPERIMENT_STATUS}${NC}"
    exit $EXPERIMENT_STATUS
fi

echo ""
echo -e "${GREEN}════════════════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}        EXPERIMENT COMPLETED - GENERATING RESULTS${NC}"
echo -e "${GREEN}════════════════════════════════════════════════════════════════${NC}"
echo ""

# Find latest results files
RESULTS_CSV=$(ls -t ${OUTPUT_DIR}/results_summary_*.csv 2>/dev/null | head -1)
DETAILED_JSON=$(ls -t ${OUTPUT_DIR}/detailed_results_*.json 2>/dev/null | head -1)

if [ -z "$RESULTS_CSV" ]; then
    echo -e "${RED}✗ No results CSV found!${NC}"
    exit 1
fi

echo -e "${CYAN}Results files:${NC}"
echo "  Summary: ${RESULTS_CSV}"
echo "  Detailed: ${DETAILED_JSON}"
echo ""

# Generate publication materials
echo -e "${CYAN}Generating publication-ready tables and analysis...${NC}"
echo ""

python3 << 'PYTHON_SCRIPT'
import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime

# Find latest results
output_dir = Path("experiments/01_llm_experiments/results/optimized_llm")
pub_dir = Path("publication/outputs")
pub_dir.mkdir(exist_ok=True)

# Load results
csv_files = sorted(output_dir.glob("results_summary_*.csv"))
if not csv_files:
    print("No results found!")
    exit(1)

results_df = pd.read_csv(csv_files[-1])
print(f"Loaded {len(results_df)} combination results")

# ============================================================================
# TABLE 1: MAIN RESULTS - PROMPT TECHNIQUE COMPARISON
# ============================================================================
print("\n" + "="*80)
print("TABLE 1: PROMPT TECHNIQUE COMPARISON")
print("="*80)

prompt_comparison = results_df.groupby('prompt_technique').agg({
    'mean_f1': ['mean', 'std', 'max', 'min'],
    'mean_precision': ['mean', 'std'],
    'mean_recall': ['mean', 'std'],
    'mean_accuracy': ['mean', 'std'],
    'buildings_tested': 'mean',
    'elapsed_time_seconds': 'sum'
}).round(4)

print("\nPrompt Technique Performance:")
print(prompt_comparison.to_string())

# Save to CSV
prompt_comparison.to_csv(pub_dir / 'table1_prompt_comparison.csv')

# LaTeX format
latex_table1 = """
\\begin{table}[h]
\\centering
\\caption{Prompt Technique Comparison for LLM-based Anomaly Detection}
\\label{tab:prompt_comparison}
\\begin{tabular}{lcccc}
\\toprule
\\textbf{Technique} & \\textbf{F1 Score} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{Accuracy} \\\\
\\midrule
"""

for technique in results_df['prompt_technique'].unique():
    tech_data = results_df[results_df['prompt_technique'] == technique]
    f1 = f"{tech_data['mean_f1'].mean():.4f} ± {tech_data['mean_f1'].std():.4f}"
    prec = f"{tech_data['mean_precision'].mean():.4f}"
    rec = f"{tech_data['mean_recall'].mean():.4f}"
    acc = f"{tech_data['mean_accuracy'].mean():.4f}"
    latex_table1 += f"{technique.replace('_', ' ').title()} & {f1} & {prec} & {rec} & {acc} \\\\\n"

latex_table1 += """\\bottomrule
\\end{tabular}
\\end{table}
"""
with open(pub_dir / 'table1_prompt_comparison.tex', 'w') as f:
    f.write(latex_table1)
print(f"✓ Saved: {pub_dir}/table1_prompt_comparison.tex")

# ============================================================================
# TABLE 2: TOP 10 FEATURE COMBINATIONS
# ============================================================================
print("\n" + "="*80)
print("TABLE 2: TOP 10 FEATURE COMBINATIONS BY F1 SCORE")
print("="*80)

top10 = results_df.nlargest(10, 'mean_f1')[[
    'combo_name', 'prompt_technique', 'num_features',
    'mean_f1', 'std_f1', 'mean_precision', 'mean_recall'
]]
print(top10.to_string(index=False))
top10.to_csv(pub_dir / 'table2_top10_combinations.csv', index=False)

# LaTeX format
latex_table2 = """
\\begin{table}[h]
\\centering
\\caption{Top 10 Feature Combinations for Anomaly Detection}
\\label{tab:top10_combinations}
\\begin{tabular}{llccccc}
\\toprule
\\textbf{Rank} & \\textbf{Features} & \\textbf{Prompt} & \\textbf{N} & \\textbf{F1} & \\textbf{Prec.} & \\textbf{Recall} \\\\
\\midrule
"""
for i, (_, row) in enumerate(top10.iterrows(), 1):
    combo = row['combo_name'].replace('_', '\\_')[:20]
    prompt = row['prompt_technique'][:5]
    latex_table2 += f"{i} & {combo} & {prompt} & {int(row['num_features'])} & {row['mean_f1']:.4f} & {row['mean_precision']:.4f} & {row['mean_recall']:.4f} \\\\\n"
latex_table2 += """\\bottomrule
\\end{tabular}
\\end{table}
"""
with open(pub_dir / 'table2_top10_combinations.tex', 'w') as f:
    f.write(latex_table2)
print(f"✓ Saved: {pub_dir}/table2_top10_combinations.tex")

# ============================================================================
# TABLE 3: ABLATION STUDY - FEATURE CATEGORY IMPACT
# ============================================================================
print("\n" + "="*80)
print("TABLE 3: ABLATION STUDY - FEATURE CATEGORY IMPACT")
print("="*80)

# Parse categories from combo names
def parse_categories(combo):
    if combo == 'no_features':
        return []
    elif combo == 'all_features':
        return ['building', 'temporal', 'environmental', 'advanced']
    else:
        cats = []
        if 'building' in combo: cats.append('building')
        if 'temporal' in combo: cats.append('temporal')
        if 'environmental' in combo: cats.append('environmental')
        if 'advanced' in combo: cats.append('advanced')
        return cats

results_df['categories'] = results_df['combo_name'].apply(parse_categories)
results_df['num_categories'] = results_df['categories'].apply(len)

# Single category impact
single_cat_results = []
baseline = results_df[results_df['combo_name'] == 'no_features']

for cat in ['building', 'temporal', 'environmental', 'advanced']:
    single = results_df[results_df['combo_name'] == f'{cat}_characteristics']
    if len(single) == 0:
        single = results_df[results_df['combo_name'] == f'{cat}_features']
    
    if len(single) > 0:
        for tech in ['base', 'chain_of_thought']:
            tech_single = single[single['prompt_technique'] == tech]
            tech_baseline = baseline[baseline['prompt_technique'] == tech]
            
            if len(tech_single) > 0 and len(tech_baseline) > 0:
                base_f1 = tech_baseline['mean_f1'].values[0]
                cat_f1 = tech_single['mean_f1'].values[0]
                improvement = cat_f1 - base_f1
                rel_improvement = (improvement / base_f1 * 100) if base_f1 > 0 else 0
                
                single_cat_results.append({
                    'category': cat,
                    'prompt': tech,
                    'baseline_f1': base_f1,
                    'with_category_f1': cat_f1,
                    'absolute_improvement': improvement,
                    'relative_improvement_%': rel_improvement
                })

ablation_df = pd.DataFrame(single_cat_results)
if len(ablation_df) > 0:
    print(ablation_df.to_string(index=False))
    ablation_df.to_csv(pub_dir / 'table3_ablation_single_category.csv', index=False)
    
    # LaTeX
    latex_table3 = """
\\begin{table}[h]
\\centering
\\caption{Ablation Study: Impact of Individual Feature Categories}
\\label{tab:ablation_categories}
\\begin{tabular}{llcccc}
\\toprule
\\textbf{Category} & \\textbf{Prompt} & \\textbf{Baseline F1} & \\textbf{With Category} & \\textbf{Δ F1} & \\textbf{Improvement} \\\\
\\midrule
"""
    for _, row in ablation_df.iterrows():
        latex_table3 += f"{row['category'].title()} & {row['prompt'][:5]} & {row['baseline_f1']:.4f} & {row['with_category_f1']:.4f} & {row['absolute_improvement']:+.4f} & {row['relative_improvement_%']:+.1f}\\% \\\\\n"
    latex_table3 += """\\bottomrule
\\end{tabular}
\\end{table}
"""
    with open(pub_dir / 'table3_ablation_single_category.tex', 'w') as f:
        f.write(latex_table3)
    print(f"✓ Saved: {pub_dir}/table3_ablation_single_category.tex")

# ============================================================================
# TABLE 4: ABLATION STUDY - NUMBER OF CATEGORIES
# ============================================================================
print("\n" + "="*80)
print("TABLE 4: ABLATION - PERFORMANCE VS NUMBER OF FEATURE CATEGORIES")
print("="*80)

num_cat_analysis = results_df.groupby(['num_categories', 'prompt_technique']).agg({
    'mean_f1': ['mean', 'std', 'count'],
    'mean_precision': 'mean',
    'mean_recall': 'mean'
}).round(4)

print(num_cat_analysis.to_string())
num_cat_analysis.to_csv(pub_dir / 'table4_ablation_num_categories.csv')

# ============================================================================
# TABLE 5: COMPREHENSIVE RESULTS MATRIX
# ============================================================================
print("\n" + "="*80)
print("TABLE 5: FULL RESULTS MATRIX")
print("="*80)

# Pivot table: combinations vs prompt techniques
pivot = results_df.pivot_table(
    index='combo_name',
    columns='prompt_technique',
    values='mean_f1',
    aggfunc='first'
).round(4)

# Add metadata
combo_features = results_df.groupby('combo_name')['num_features'].first()
pivot['num_features'] = combo_features

# Sort by best performance
pivot['best_f1'] = pivot[['base', 'chain_of_thought']].max(axis=1)
pivot = pivot.sort_values('best_f1', ascending=False)
pivot = pivot.drop('best_f1', axis=1)

print(pivot.to_string())
pivot.to_csv(pub_dir / 'table5_full_results_matrix.csv')

# ============================================================================
# SUMMARY STATISTICS
# ============================================================================
print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)

summary = {
    'total_combinations': len(results_df),
    'total_buildings_tested': results_df['buildings_tested'].iloc[0] if len(results_df) > 0 else 0,
    'best_f1': results_df['mean_f1'].max(),
    'best_combination': results_df.loc[results_df['mean_f1'].idxmax(), 'combo_name'],
    'best_prompt': results_df.loc[results_df['mean_f1'].idxmax(), 'prompt_technique'],
    'worst_f1': results_df['mean_f1'].min(),
    'avg_f1': results_df['mean_f1'].mean(),
    'std_f1': results_df['mean_f1'].std(),
    'total_runtime_hours': results_df['elapsed_time_seconds'].sum() / 3600,
    'base_avg_f1': results_df[results_df['prompt_technique'] == 'base']['mean_f1'].mean(),
    'cot_avg_f1': results_df[results_df['prompt_technique'] == 'chain_of_thought']['mean_f1'].mean(),
}

print(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                          EXPERIMENT SUMMARY                                   ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Total Combinations Tested: {summary['total_combinations']:>4}                                           ║
║  Buildings per Combination: {summary['total_buildings_tested']:>4}                                           ║
║  Total Runtime: {summary['total_runtime_hours']:.2f} hours                                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  BEST RESULT:                                                                 ║
║    Combination: {summary['best_combination']:<40}                ║
║    Prompt: {summary['best_prompt']:<20}                                        ║
║    F1 Score: {summary['best_f1']:.4f}                                                          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  PROMPT TECHNIQUE COMPARISON:                                                 ║
║    Base Prompt Avg F1: {summary['base_avg_f1']:.4f}                                                ║
║    Chain-of-Thought Avg F1: {summary['cot_avg_f1']:.4f}                                            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  OVERALL:                                                                     ║
║    Average F1: {summary['avg_f1']:.4f} ± {summary['std_f1']:.4f}                                            ║
║    Range: [{summary['worst_f1']:.4f}, {summary['best_f1']:.4f}]                                                   ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")

# Save summary
with open(pub_dir / 'experiment_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)

print(f"\n✓ All publication materials saved to: {pub_dir}/")
print("  - table1_prompt_comparison.csv / .tex")
print("  - table2_top10_combinations.csv / .tex")
print("  - table3_ablation_single_category.csv / .tex")
print("  - table4_ablation_num_categories.csv")
print("  - table5_full_results_matrix.csv")
print("  - experiment_summary.json")
PYTHON_SCRIPT

echo ""
echo -e "${GREEN}════════════════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}        ✓ EXPERIMENT AND ANALYSIS COMPLETE!${NC}"
echo -e "${GREEN}════════════════════════════════════════════════════════════════${NC}"
echo ""
echo -e "Results:"
echo -e "  ${CYAN}Raw Data:${NC} ${OUTPUT_DIR}/"
echo -e "  ${CYAN}Publication Tables:${NC} ${PUBLICATION_DIR}/"
echo ""
echo -e "${CYAN}════════════════════════════════════════════════════════════════${NC}"
