"""The RULER paper judge prompt (arXiv 2609.25270, Appendix H.2, verbatim) and the item formatting used by this repo (the paper does not specify it)."""
from .ruler_judge import WEIGHTS

# H.2 text, {user_prompt} and {rubric_items_formatted} placeholders.
PAPER_JUDGE_PROMPT = """You are an expert visual evaluator for a text-to-SVG generation task. You will evaluate a rendered image produced from SVG code.
Inputs.
You are given the user prompt, the candidate image, and a rubric with several evaluation items.
User prompt: {user_prompt}
Rubric: {rubric_items_formatted}
Evaluate the candidate image separately for each rubric item.
Evaluation Rules.
1. Strictly Follow the Rubric.
The rubric is the complete evaluation standard. Do not introduce requirements that are not stated in the current rubric item. Base your judgment only on visible evidence in the image. Do not guess intent.
2. Continuous Band Scoring.
Each rubric item includes a scoring guide defining continuous score bands, such as 0.9\u20131.0 or 0.4\u20130.6. First, map the visible evidence to the correct score band. Then, assign a precise decimal value that reflects the exact execution quality within that tier. Do not default to high scores just because the image is not blank or broadly recognizable.
3. Score Calibration.
Scores of 0.9\u20131.0 are reserved for near-perfect satisfaction with no visible weakness. Scores of 0.7\u20130.8 mean strong but not exceptional. Scores of 0.45\u20130.6 indicate mediocre satisfaction: the image partially satisfies the item but has obvious limitations. Scores of 0.2\u20130.4 indicate weak or flawed evidence. Scores of 0.0\u20130.15 indicate absent, contradicted, or failed evidence. Do not inflate scores. \u201cNot blank\u201d and \u201croughly recognizable\u201d do not justify scores above 0.6.
4. Independent Scoring.
Score each rubric item independently. Do not let the score of one item affect the score of any other item.
Output Format.
Return only a valid JSON object. Write the reason before the satisfaction score.
{{
 "items": [
  {{
   "item_index": 1,
   "title": "Item Title",
   "reason": "Briefly evaluate the visible evidence against the scoring guide.",
   "satisfaction": 0.0
  }}
 ]
}}"""
def paper_rubric_text(items):
    return "\n".join(f"{i + 1}. {x['title']} (weight {WEIGHTS[i]})\n   Description: {x['description']}\n   Scoring guide: {x['guide']}" for i, x in enumerate(items))
