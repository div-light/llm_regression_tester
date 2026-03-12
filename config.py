# Model under test
BASELINE_MODEL = "claude-opus-4-6"
TEST_MODELS = ["claude-sonnet-4-6", "claude-haiku-4-5-20251001"]

# Semantic drift threshold — scores below this are flagged as regressions
DRIFT_THRESHOLD = 0.7

# Where JSON results are written
RESULTS_DIR = "results"

# Token budget per call
MAX_TOKENS = 512
