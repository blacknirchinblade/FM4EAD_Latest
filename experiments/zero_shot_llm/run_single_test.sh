#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
#===============================================================================
# Single Building Test Runner
#===============================================================================
# A simple wrapper script for running single building tests with common options
#
# Usage:
#   ./run_single_test.sh <building_id> [options]
#
# Examples:
#   ./run_single_test.sh 1189                    # Basic test
#   ./run_single_test.sh 1189 --quick            # Quick test (20 windows)
#   ./run_single_test.sh 1189 --full             # Full test
#   ./run_single_test.sh 1189 --week             # 1-week windows
#===============================================================================

set -e

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
RED='\033[0;31m'
NC='\033[0m'

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Check arguments
if [ $# -lt 1 ]; then
    echo -e "${CYAN}===============================================================================${NC}"
    echo -e "${GREEN}   Single Building Test Runner${NC}"
    echo -e "${CYAN}===============================================================================${NC}"
    echo ""
    echo -e "${YELLOW}Usage:${NC}"
    echo "  ./run_single_test.sh <building_id> [preset] [extra_args...]"
    echo ""
    echo -e "${YELLOW}Presets:${NC}"
    echo "  --quick      Quick test (20 windows max)"
    echo "  --full       Full building test (all windows)"
    echo "  --day        24-hour windows (default)"
    echo "  --week       1-week windows (168 hours)"
    echo "  --explain    Enable explanation mode"
    echo ""
    echo -e "${YELLOW}Examples:${NC}"
    echo "  ./run_single_test.sh 1189"
    echo "  ./run_single_test.sh 1189 --quick"
    echo "  ./run_single_test.sh 1189 --full --week"
    echo "  ./run_single_test.sh 1189 --model mistral:7b"
    echo ""
    echo -e "${YELLOW}For all options, run:${NC}"
    echo "  ../../start.sh experiment single -- --help"
    echo ""
    exit 1
fi

BUILDING_ID=$1
shift

# Parse presets and collect extra args
WINDOW_SIZE="24"
MAX_WINDOWS=""
EXPLANATION_NEEDED=""
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --quick)
            MAX_WINDOWS="--max-windows 20"
            shift
            ;;
        --full)
            MAX_WINDOWS=""
            shift
            ;;
        --day)
            WINDOW_SIZE="24"
            shift
            ;;
        --week)
            WINDOW_SIZE="168"
            shift
            ;;
        --explain)
            EXPLANATION_NEEDED="--explanation-needed"
            shift
            ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
    esac
done

echo -e "${CYAN}===============================================================================${NC}"
echo -e "${GREEN}   Running Single Building Test${NC}"
echo -e "${CYAN}===============================================================================${NC}"
echo ""
echo -e "${YELLOW}Building ID:${NC}    $BUILDING_ID"
echo -e "${YELLOW}Window Size:${NC}    $WINDOW_SIZE hours"
echo -e "${YELLOW}Max Windows:${NC}    ${MAX_WINDOWS:-unlimited}"
echo -e "${YELLOW}Explanation:${NC}    ${EXPLANATION_NEEDED:-disabled}"
echo -e "${YELLOW}Extra Args:${NC}     ${EXTRA_ARGS:-none}"
echo ""

# Build command
CMD="../../start.sh experiment single -- \
    --building $BUILDING_ID \
    --window-size $WINDOW_SIZE \
    $MAX_WINDOWS \
    $EXPLANATION_NEEDED \
    $EXTRA_ARGS"

echo -e "${YELLOW}Command:${NC}"
echo "  $CMD"
echo ""

# Run
echo -e "${GREEN}Starting...${NC}"
echo ""
eval $CMD

echo ""
echo -e "${GREEN}✓ Completed!${NC}"
