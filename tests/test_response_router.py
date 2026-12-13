import unittest
from collections import OrderedDict
from unittest.mock import patch

from dori_ai.response_engine import ResponseEngine


class FakeMemory:
    def context(self, query, k=5):
        return "사용자는 돌이 사이트를 만들고 있어."


class FakeDialogue:
    def __init__(self):
        self.history = []
        self.memory = FakeMemory()

    def add_turn(self, user, assistant):
        self.history.extend([("user", user), ("dori", assistant)])


class FakeKnowledge:
    def answer(self, query, threshold=0.70):
        return None


class FreeRoutingTests(unittest.TestCase):
    def test_creative_and_transform_requests_do_not_trigger_search(self):
        self.assertFalse(ResponseEngine._needs_web("짧은 시를 써줘?"))
        self.assertFalse(ResponseEngine._needs_web("Translate this sentence for me"))
        self.assertFalse(ResponseEngine._needs_web("기분이 우울해. 오늘은 무슨 얘기할까?"))
        self.assertTrue(ResponseEngine._needs_web("오늘 날씨 어때?"))

    def test_free_offline_mode_has_useful_conversation_fallbacks(self):
        supportive = ResponseEngine._offline_conversation("기분이 조금 우울해")
        self.assertIn("이야기해 줘", supportive)
        capabilities = ResponseEngine._offline_conversation("너는 뭐 할 수 있어?")
        self.assertIn("번역", capabilities)
        joke = ResponseEngine._offline_conversation("농담해 줘")
        self.assertIn("돌이", joke)

    def test_live_query_is_classified_separately(self):
        self.assertTrue(ResponseEngine._is_time_sensitive("오늘 원달러 환율"))
        self.assertFalse(ResponseEngine._is_time_sensitive("피타고라스 정리 설명해줘"))

    def test_question_mark_alone_does_not_trigger_web_search_for_word_problem(self):
        question = "사과가 3개 있었고 2개를 더 샀어. 그다음 1개를 먹었다면 몇 개가 남아? 계산도 간단히 보여 줘."
        self.assertFalse(ResponseEngine._needs_web(question))
        answer = ResponseEngine._reasoning_answer(question)
        self.assertIn("3+2-1", answer)
        self.assertIn("1개를 먹어서", answer)
        self.assertIn("4개가 남아", answer)

    def test_common_korean_to_english_translation_uses_offline_template(self):
        question = "Translate this Korean sentence into English. Output a natural translation: '나는 사과를 좋아해.'"
        self.assertFalse(ResponseEngine._needs_web(question))
        self.assertEqual(ResponseEngine._translation_answer(question, "en"), "I like apples.")

    def test_fast_transformer_generation_has_bounded_token_budget(self):
        from types import SimpleNamespace
        engine = ResponseEngine.__new__(ResponseEngine)
        engine.tok = object()
        engine.model = object()
        dialogue = SimpleNamespace(build_prompt=lambda _user: "prompt")
        with patch("dori_ai.response_engine.generate", return_value="ok") as generated:
            engine._neural("Translate this", dialogue, "en", deep=False)
        self.assertEqual(generated.call_args.args[3], 32)

    def test_arithmetic_only_instruction_returns_only_the_number(self):
        question = "7 + 8의 답을 숫자 하나만 써 줘. 설명은 하지 마."
        self.assertEqual(ResponseEngine._reasoning_answer(question), "15")
        question = "9 × 9를 계산해. 숫자만 답해."
        self.assertEqual(ResponseEngine._reasoning_answer(question), "81")

    def test_core_static_facts_are_answered_without_encyclopedia_lookup(self):
        self.assertIn("H₂O", ResponseEngine._builtin_answer("물의 화학식은 무엇이야?"))
        self.assertIn("πr²", ResponseEngine._builtin_answer("원의 넓이 공식은?"))
        security = ResponseEngine._builtin_answer("API 비밀 키를 공개 GitHub 저장소에 직접 넣어도 될까? 안전한 대안도 알려줘.")
        self.assertIn("환경 변수", security)
        self.assertIn("폐기", security)

    def test_configured_self_hosted_model_handles_open_ended_chat_without_search(self):
        dialogue = FakeDialogue()
        engine = ResponseEngine.__new__(ResponseEngine)
        engine.dialogues = OrderedDict([("anonymous", dialogue)])
        engine.max_dialogues = 64
        engine.smalltalk = {}
        engine.kb = FakeKnowledge()
        engine.web_enabled = False
        engine.llm_enabled = True

        with patch.object(ResponseEngine, "_site_answer", return_value=None), \
             patch.object(ResponseEngine, "_reasoning_answer", return_value=None), \
             patch.object(ResponseEngine, "_builtin_answer", return_value=None), \
             patch("dori_ai.response_engine.math_answer", return_value=None), \
             patch("dori_ai.response_engine.llm_answer", return_value="그랬구나. 어떤 점이 가장 마음에 걸리는지 이야기해 줘.") as llm:
            answer = engine.reply("기분이 조금 가라앉아 있어.")

        self.assertIn("어떤 점", answer)
        self.assertEqual(llm.call_count, 1)
        self.assertEqual(llm.call_args.kwargs["memory_context"], "사용자는 돌이 사이트를 만들고 있어.")
        self.assertEqual(llm.call_args.kwargs["evidence"], None)

if __name__ == "__main__":
    unittest.main()
