"""Deterministic lexical checks for short factual answers."""

import re
from decimal import Decimal, localcontext
from uuid import UUID

from app.evaluation.inputs import usable_text
from app.evaluation.schemas import EvaluationResult
from app.evaluation.scoring import score_response


_STOP_WORDS = set("""
    a about above after again against all am an and any are as at be because been
    before being below between both but by can could did do does doing down during
    each few for from further had has have he her here hers him his how i if in
    into is it its itself just many me more most much my of off on once only or
    other our out own same she should so some such than that the their them then
    there these they this those through to too until up very was we were what
    when where which while who whom why will with would you your please
""".split())
_NEGATIONS = {"not", "no", "nor", "never", "without", "neither", "cannot"}
_INTRO = re.compile(
    r"^(?:according to|based on|as (?:stated|mentioned) in|from)\s+"
    r"(?:the\s+)?(?:(?:provided|given|supplied)\s+)?"
    r"(?:context|passage|text|information|source|document)(?:\s+provided)?\b[\s,:]*", re.I,
)
_CURRENCIES = {
    "$": "usd", "dollar": "usd", "dollars": "usd", "€": "eur", "euros": "eur", "euro": "eur",
    "£": "gbp", "pounds": "gbp", "pound": "gbp", "₹": "inr", "rupees": "inr", "rupee": "inr",
    "percent": "%", "rs.": "inr",
}
_SCALE = {"k": 3, "thousand": 3, "m": 6, "mn": 6, "million": 6, "b": 9, "bn": 9,
          "billion": 9, "trillion": 12, "lakh": 5, "crore": 7}
_TOKEN = re.compile(
    r"(?<!\w)(?P<sign>[+-])?(?:(?P<prefix>[$€£₹]|usd|eur|gbp|inr|rs\.)\s*)?"
    r"(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?:\.\d+)?)"
    r"(?:\s*(?P<scale>thousand|million|billion|trillion|lakh|crore|mn|bn|[kmb])\b)?"
    r"(?:\s*(?P<unit>%|(?:usd|eur|gbp|inr|dollars?|euros?|pounds?|rupees?|percent)\b))?"
    r"(?!\w)|\w+", re.I,
)


def _tokens(text: str) -> list[str]:
    text = _INTRO.sub("", text.strip().replace("**", "").replace("[REDACTED]", ""))
    text = re.sub(r"n['’]t\b", " not", text, flags=re.I).replace("−", "-")
    terms = []
    for match in _TOKEN.finditer(text):
        if match["number"]:
            number = match["number"].replace(",", "")
            unit = (match["prefix"] or match["unit"] or "number").casefold()
            scale = (match["scale"] or "").casefold()
            # Keep each quantity indivisible, including sign, scale and currency.
            with localcontext() as ctx:
                ctx.prec = max(28, len(number))
                amount = Decimal(number).scaleb(_SCALE.get(scale, 0))
                if match["sign"] == "-":
                    amount = -amount
                terms.append(f"#{_CURRENCIES.get(unit, unit)}:{amount.normalize():f}")
            continue
        word = match[0].casefold()
        if word in _STOP_WORDS:
            continue
        if word in _NEGATIONS:
            word = "not"
        elif len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is", "ies")):
            word = word[:-1]
        elif len(word) > 4 and word.endswith(("sed", "ced", "ved", "zed")):
            word = word[:-1]
        terms.append(word)
    return terms


def _claims(text: str) -> list[list[str]]:
    text = re.sub(r"\bRs\.\s*(?=\d)", "INR ", text, flags=re.I)
    parts = re.split(r"(?<=[.!?;])\s+|\n+|\s+(?:but|whereas|however)\s+", text, flags=re.I)
    return [terms for part in parts if (terms := _tokens(part))]


def _amounts(words):
    return {word for word in words if word.startswith("#")}


def _reference_match(answer, reference):
    """Match whole normalized terms in order, rejecting competing values."""
    expected = _tokens(reference)
    if not expected or not answer:
        return None
    amounts = _amounts(expected)
    if amounts:
        units = {value.split(":")[0] for value in amounts}
        actual = {value for claim in answer for value in _amounts(claim) if value.split(":")[0] in units}
        if actual != amounts:
            return 0.0
    phrase = " " + " ".join(expected) + " "
    for claim in answer:
        if ("not" in claim) != ("not" in expected):
            continue
        if phrase in " " + " ".join(claim) + " ":
            return 1.0
    return 0.0


def _coverage(required, supplied):
    if not required or not supplied:
        return None
    return len(required & supplied) / len(required)


def _grounding(answer, context, question_words):
    """A numeric claim needs matching quantities and polarity in the same sentence."""
    if not answer or not context:
        return None
    passages = [set(claim) for claim in context]
    supported = total = 0
    for claim in answer:
        terms = set(claim)
        amounts = _amounts(terms)
        total += len(terms)
        # Choose the most relevant sentence before checking the value. A number
        # in an unrelated sentence must not rescue a conflicting answer.
        topic = (terms - amounts - {"not"}) or question_words
        best_overlap = matched = 0
        for passage in passages:
            overlap = len(topic & passage)
            if overlap < best_overlap:
                continue
            if overlap > best_overlap:
                best_overlap, matched = overlap, 0
            if ("not" in terms) == ("not" in passage) and amounts <= passage:
                matched = max(matched, len(terms & passage))
        supported += matched
    return supported / total


class RuleBasedEvaluator:
    """Evaluate responses using simple deterministic text-matching rules."""

    def evaluate(
        self,
        question: str,
        answer: str,
        run_id: UUID,
        reference_answer: str | None = None,
        context: str | None = None,
    ) -> EvaluationResult:
        if not usable_text(question):
            raise ValueError("question must be a non-empty string.")
        if not usable_text(answer):
            raise ValueError("answer must be a non-empty string.")
        if reference_answer is not None and not reference_answer.strip():
            raise ValueError("reference_answer must not be empty when provided.")

        question_words = set(_tokens(question))
        claims = _claims(answer)
        passages = _claims(context or "")
        correctness = None
        if reference_answer and "[REDACTED]" not in answer and "[REDACTED]" not in reference_answer:
            correctness = _reference_match(claims, reference_answer)
        relevance = _coverage(question_words, set().union(*claims))
        context_relevance = _coverage(question_words, set().union(*passages))
        faithfulness = _grounding(claims, passages, question_words)
        observations = []
        if relevance is not None:
            observations.append(f"The answer covers {relevance:.0%} of the question keywords.")
        if correctness is not None:
            observations.append("The normalized reference matches." if correctness else
                                "Check the reference wording, quantities and negation.")
        if faithfulness is not None:
            observations.append(f"Context supports {faithfulness:.0%} of answer terms after quantity and negation checks.")
        if context_relevance is not None:
            observations.append(f"The context covers {context_relevance:.0%} of the question keywords.")
        feedback = (" ".join(observations) + " Lexical checks can miss paraphrases or contradictions."
                    if observations else "Insufficient meaningful text for a lexical score.")
        return score_response(
            run_id, "rule_based", relevance=relevance, correctness=correctness,
            context_relevance=context_relevance, faithfulness=faithfulness, feedback=feedback,
        )
