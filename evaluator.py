"""
Semantic drift evaluator.

Uses a lightweight Claude model as the LLM judge inside DeepEval's GEval metric,
so no OpenAI key is needed — just ANTHROPIC_API_KEY.
"""
import anthropic
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from config import DRIFT_THRESHOLD


class ClaudeJudge(DeepEvalBaseLLM):
    """Wraps claude-haiku as DeepEval's evaluation LLM."""

    MODEL = "claude-haiku-4-5-20251001"

    def __init__(self):
        self._client = anthropic.Anthropic()

    def load_model(self):
        return self._client

    def generate(self, prompt: str) -> str:
        response = self._client.messages.create(
            model=self.MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return self.MODEL


_judge = None


def get_judge() -> ClaudeJudge:
    global _judge
    if _judge is None:
        _judge = ClaudeJudge()
    return _judge


def evaluate_drift(
    prompt: str,
    baseline_output: str,
    test_output: str,
    threshold: float = DRIFT_THRESHOLD,
) -> tuple[float, str]:
    """
    Score semantic equivalence between baseline and test outputs.

    Returns:
        (score, reason) where score is 0.0–1.0 and reason is the judge's explanation.
    """
    metric = GEval(
        name="SemanticEquivalence",
        criteria=(
            "Determine whether the actual output conveys the same core meaning, "
            "key facts, and intent as the expected output. Minor wording differences "
            "are acceptable. Penalise missing information, contradictions, or "
            "significant changes in tone or completeness."
        ),
        evaluation_params=[
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        model=get_judge(),
        threshold=threshold,
    )

    test_case = LLMTestCase(
        input=prompt,
        actual_output=test_output,
        expected_output=baseline_output,
    )

    metric.measure(test_case)
    return metric.score, metric.reason
