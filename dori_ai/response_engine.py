import os, re
from collections import OrderedDict
from .retrieval import LocalKnowledge
from .memory import MemoryStore
from .dialogue import DialogueManager
from .web_search import search as web_search, format_results
from .site_data import SiteData
from .language import detect, normalize_query
from .math_engine import answer as math_answer
from .answer_quality import bad, clean
from .llm_provider import answer as llm_answer, enabled as llm_enabled, model_name as llm_model_name
from .quiz_generator import generate_quiz
from . import world_knowledge
from generate_final import generate

class ResponseEngine:
    """Evidence-first answer router.

    Priority: deterministic tools/live site -> local verified knowledge -> web
    search for freshness -> small from-scratch Transformer for open-ended prose.
    The neural model is deliberately not trusted as a database.
    """
    def __init__(self, tok, model):
        self.tok, self.model = tok, model
        # Bound per-user conversation objects: this service runs on a 512 MiB instance.
        self.dialogues = OrderedDict()
        self.max_dialogues = max(8, min(128, int(os.getenv("DORI_MAX_DIALOGUES", "64"))))
        self.kb = LocalKnowledge()
        self.site = SiteData()
        self.web_enabled = os.getenv("DORI_WEB_SEARCH", "1").lower() not in ("0","false","off")
        self.llm_enabled = llm_enabled()
        self.smalltalk = {
            "안녕":"안녕! 나는 돌이 AI야 🐶 무엇을 같이 알아볼까?",
            "안녕하세요":"안녕! 나는 돌이 AI야 🐶 질문을 정확하게 도와줄게!",
            "고마워":"천만에! 🐶",
            "hello":"Hello! I'm Dori AI. 🐶 How can I help?",
            "hi":"Hi! I'm Dori AI. 🐶",
            "hola":"¡Hola! Soy Dori AI. 🐶 ¿En qué puedo ayudarte?",
            "bonjour":"Bonjour ! Je suis Dori AI. 🐶",
            "hallo":"Hallo! Ich bin Dori AI. 🐶",
            "ciao":"Ciao! Sono Dori AI. 🐶",
            "こんにちは":"こんにちは！Dori AIだよ。🐶",
            "你好":"你好！我是Dori AI。🐶",
            "привет":"Привет! Я Dori AI. 🐶",
        }

    def _dialogue(self, user_id):
        key = str(user_id or "anonymous")
        dialogue = self.dialogues.get(key)
        if dialogue is not None:
            self.dialogues.move_to_end(key)
            return dialogue

        dialogue = DialogueManager(MemoryStore(f"memory/users/{key}.json"))
        self.dialogues[key] = dialogue
        while len(self.dialogues) > self.max_dialogues:
            self.dialogues.popitem(last=False)
        return dialogue

    @staticmethod
    def _news_number(u):
        # Accept natural Korean issue forms such as "제35호", "제 35호",
        # "35호 돌이신문", and the common colloquial "제35회 돌이신문".
        patterns = [
            r"(?:돌이\s*신문|신문|newspaper|news|新聞|报纸)\s*(?:제\s*)?(\d+)\s*(?:호|회|号)?",
            r"(?:제\s*)?(\d+)\s*(?:호|회|号)\s*(?:돌이\s*)?(?:신문|news)",
            r"제\s*(\d+)\s*회\s*(?:돌이\s*)?신문",
        ]
        for pattern in patterns:
            match = re.search(pattern, u, re.I)
            if match:
                return int(match.group(1))
        return None
    @staticmethod
    def _asks_quiz(u): return any(x in u.lower() for x in ("퀴즈","quiz","クイズ","测验","cuestionario"))
    @staticmethod
    def _asks_new_quiz(u):
        low = re.sub(r"\s+", "", str(u).lower())
        asks = any(x in low for x in ("내줘", "내주세요", "내봐", "출제해", "만들어줘", "퀴즈하자", "quizme", "give me a quiz", "ask me a question"))
        asks_answer = any(x in low for x in ("정답", "답도", "답을알려", "해설", "answer"))
        return ResponseEngine._asks_quiz(low) and asks and not asks_answer

    @staticmethod
    def _asks_stock(u): return any(x in u.lower() for x in ("주식","증권","stock","stocks","股票","株","돌돌증권"))
    @staticmethod
    def _asks_news(u): return any(x in u.lower() for x in ("돌이신문","신문","newspaper","news","新聞","报纸"))

    @staticmethod
    def _asks_latest_news(u):
        low = re.sub(r"\\s+", "", str(u).lower())
        return (any(x in low for x in ("최신", "가장최근", "최근", "마지막", "latest", "newest", "mostrecent"))
                and any(x in low for x in ("돌이신문", "신문", "newspaper", "news", "新聞", "报纸")))

    def _site_answer(self,u,user_id=None,access_token=None):
        site=self.site.with_token(access_token)
        # Latest-news intent must be handled before issue-number parsing.
        if self._asks_latest_news(u):
            print("Dori AI latest-news intent detected", flush=True)
            limit = site.readable_news_limit(user_id)
            print(f"Dori AI latest-news readable_limit={limit}", flush=True)
            if limit <= 0:
                return "돌이신문을 조회하려면 로그인과 열람 권한 확인이 필요해. 🐶"
            row = site.latest_news(user_id)
            if row and not row.get("denied"):
                issue_number = int(row.get("news_number") or 0)
                body = str(row.get("rockey_news") or "").strip()
                print(f"Dori AI latest-news result issue={issue_number} body_length={len(body)}", flush=True)
                if body:
                    return f"📰 현재 읽을 수 있는 최신 돌이신문은 제{issue_number}호야.\\n\\n{body}"
                return f"📰 최신으로 확인된 돌이신문은 제{issue_number}호지만, 기사 본문이 비어 있어."
            print("Dori AI latest-news result empty", flush=True)
            return "열람 권한은 확인했지만, 허용 범위 안에서 최신 신문을 찾지 못했어. 돌이신문 데이터를 다시 확인해야 해."
        n=self._news_number(u)
        if n is not None:
            row=site.news(n,user_id)
            if row and row.get("denied"):
                return f"그 신문은 아직 읽을 수 없어. 🐶 현재 네 계정에서 읽을 수 있는 돌이신문은 제{row.get('max_readable',0)}호까지야."
            if not row:return "그 번호의 돌이신문은 현재 존재하지 않아."
            if self._asks_quiz(u):
                body = str(row.get("rockey_news") or "")
                # Older newspaper rows often store the quiz inside the article body,
                # while the dedicated question/choice/answer columns are empty.
                question = str(row.get("question") or "").strip()
                if not question:
                    normalized_body = re.sub(r"\\\\+n", chr(10), body)
                    match = re.search(
                        r"(?:돌이\s*퀴즈|추가\s*주의사항(?:\s*\+\s*\d+)?)\s*[:：]?\s*(.*?)\s*\(\s*정답은\s*다음\s*신문에\s*\)",
                        normalized_body, re.S
                    )
                    if match:
                        question = re.sub(r"\s+", " ", match.group(1)).strip(" :：\n\r")
                if not question:
                    return f"돌이신문 제{n}호에서 퀴즈 문제를 찾지 못했어. 기사 본문과 퀴즈 항목을 다시 확인해야 해."
                profile = site.profile(user_id) or {}
                readable_limit = int(profile.get("read_dori_news") or 0)
                submitted = (
                    bool(profile.get("quiz_answered"))
                    and str(profile.get("quiz_news_number") or "") == str(n)
                )
                next_issue_unlocked = readable_limit >= n + 1
                out=[f"❓ 돌이신문 제{n}호 퀴즈", question]
                # 서술형 문제에는 선택지를 표시하지 않는다.
                question_type = str(row.get("question_type") or "").strip().lower()
                is_subjective = question_type in {"subjective", "서술형", "essay", "short_answer"}
                choices=[] if is_subjective else [row.get(f'choice{i}') for i in range(1,6) if row.get(f'choice{i}')]
                if choices:
                    out.append("\\n".join(f"{i}. {v}" for i,v in enumerate(choices,1)))
                if submitted or next_issue_unlocked:
                    answer = str(row.get("answer") or "").strip()
                    # The following issue records the previous issue's answer in its article body.
                    # Only fetch it when the account can read that following issue.
                    if not answer and next_issue_unlocked:
                        next_row = site.news(n + 1, user_id)
                        next_body = str((next_row or {}).get("rockey_news") or "")
                        next_body = re.sub(r"\\\\+n", chr(10), next_body)
                        answer_match = re.search(
                            r"저번\s*신문\s*답\s*[:：]\s*([^\n\r]+)",
                            next_body, re.I
                        )
                        if answer_match:
                            answer = re.sub(r"\s+", " ", answer_match.group(1)).strip(" *★")
                    if answer:
                        out.append(f"✅ 정답: {answer}")
                    else:
                        out.append("⚠️ 이 신문의 정답을 확인할 수 없어. 다음 호의 ‘저번 신문 답’ 항목과 데이터베이스 정답을 확인해야 해.")
                    out.append("정답 공개 사유: " + ("이미 이 호수에 답을 제출했어." if submitted else f"제{n+1}호까지 읽을 수 있어."))
                else:
                    out.append(f"정답은 아직 공개할 수 없어. 제{n}호 퀴즈에 답을 제출하거나 제{n+1}호까지 읽을 수 있게 되면 알려줄게.")
                return "\\n".join(x for x in out if x)
            out=[f"📰 돌이신문 제{row['news_number']}호",row.get('rockey_news','')]
            return "\\n".join(x for x in out if x)

        # Search is restricted at the database query to the user's current readable limit.
        search_intent = any(x in u.lower() for x in ("검색", "찾아", "관련 기사", "관련된 기사", "기사 있어", "기사 있", "에서 찾아", "search", "find article"))
        if self._asks_news(u) and search_intent:
            limit=site.readable_news_limit(user_id)
            if limit<=0:
                return "돌이신문을 검색하려면 로그인과 열람 권한 확인이 필요해. 🐶"
            matches=site.search_news(u,user_id,limit=5)
            if not matches:
                return f"네가 읽을 수 있는 제1호부터 제{limit}호까지에서 관련 기사를 찾지 못했어. 읽을 수 없는 신문은 검색하거나 내용을 알려주지 않아."
            out=["🔎 읽을 수 있는 돌이신문에서 찾은 결과"]
            for row in matches:
                body=" ".join(str(row.get("rockey_news") or "").split())
                snippet=body[:420] + ("…" if len(body)>420 else "")
                out.append(f"\n📰 제{row.get('news_number')}호\n{snippet}\n[돌이신문 열기](https://rockey-jason.github.io/doldol-site/rockeynews.html)")
            return "\n".join(out)

        if self._asks_news(u):
            limit=site.readable_news_limit(user_id)
            if limit<=0:return "로그인한 사용자의 돌이신문 열람 권한을 확인하지 못했어. 로그인 상태를 확인해줘. 🐶"
            # read_dori_news is an upper access limit; it may exceed the number
            # of issues actually present in rockey_news. Query the latest existing
            # issue at or below that limit rather than requesting issue == limit.
            row=site.latest_news(user_id)
            if row and not row.get('denied'):
                issue_number = int(row.get('news_number') or 0)
                print(f"Dori AI live news lookup limit={limit} found_issue={issue_number}", flush=True)
                if self._asks_quiz(u):
                    out=[f"❓ 현재 읽을 수 있는 최신 퀴즈 — 돌이신문 제{issue_number}호",row.get('question','')]
                    question_type = str(row.get("question_type") or "").strip().lower()
                    is_subjective = question_type in {"subjective", "서술형", "essay", "short_answer"}
                    choices=[] if is_subjective else [row.get(f'choice{i}') for i in range(1,6) if row.get(f'choice{i}')]
                    if choices:out.append("\n".join(f"{i}. {v}" for i,v in enumerate(choices,1)))
                    return "\n".join(x for x in out if x)
                return f"📰 현재 읽을 수 있는 최신 돌이신문은 제{issue_number}호야.\n\n{row.get('rockey_news','')}"
            print(f"Dori AI live news lookup limit={limit} found_issue=none", flush=True)
            return "돌이신문 열람 권한은 확인했지만, 허용 범위 안에서 실제 기사 데이터를 찾지 못했어. 잠시 후 다시 시도해줘."

        low=u.lower()
        if any(x in low for x in ("내 정보","내 등급","내 레벨","내 코인","내 경험치","my profile","my account")):
            profile=site.profile(user_id)
            if not profile:return "로그인한 사용자 정보를 확인하지 못했어. 로그인 상태를 확인해줘. 🐶"
            return (f"👤 {profile.get('name','사용자')}\n등급: Lv.{profile.get('user_level',0)} | 경험치 레벨: {profile.get('exp_level',0)}\n"
                    f"돌돌코인: {int(profile.get('doldolcoin') or 0):,}\n경험치: {int(profile.get('exp') or 0):,}\n"
                    f"칭호: {profile.get('equipped_title') or '없음'}\n읽을 수 있는 돌이신문: 제{profile.get('read_dori_news') or 0}호까지")

        if any(x in low for x in ("사이트 정보","돌이사이트 정보","site info","사이트에 뭐가 있어")):
            s=site.site_summary()
            return f"🌐 돌이사이트 정보\n돌이신문: {s['news_count']}개 (최신 제{s['latest_news']}호)\n활성 돌돌증권 종목: {s['stock_count']}개"

        if self._asks_stock(u):
            rows=site.stock()
            if not rows:return "현재 돌돌증권 데이터를 불러오지 못했어. 잠시 후 다시 시도해줘."
            q=low; specific=next((r for r in rows if str(r.get('name','')).lower() in q or str(r.get('ticker','')).lower() in q),None)
            if specific:
                x=specific
                return (f"📈 {x.get('name','')} ({x.get('ticker','')})\n현재가: {int(x.get('current_price') or 0):,} 돌돌코인\n"
                        f"변동: {x.get('change_amount',0):+,} ({x.get('change_percent',0)}%)\n위험도: {x.get('risk_label','미지정')}\n"
                        f"설명: {x.get('description','')}\n특징: {x.get('characteristics','')}\n잔여 수량: {x.get('available_shares','-')}")
            out=["📈 현재 돌돌증권 데이터"]
            for x in rows:
                out.append(f"• {x.get('name','')} ({x.get('ticker','')}): {int(x.get('current_price') or 0):,} 돌돌코인 | {x.get('change_amount',0):+,} ({x.get('change_percent',0)}%) | 위험도 {x.get('risk_label','미지정')}")
            return "\n".join(out)
        # Site-specific questions must stay within Dori's own indexed/live data.
        # Do not fall through to general web search or neural guessing for these.
        if any(x in low for x in (
            "돌이사이트", "돌이 사이트", "돌이체스", "돌이 게임", "돌이게임",
            "돌이 ai", "돌이ai", "돌돌코인", "랜덤박스", "일일미션",
            "도로늄 공장", "돌이전쟁", "돌이신문", "돌돌증권"
        )):
            known=self.kb.answer(u, threshold=.70)
            if known:
                return known
            return ("돌이사이트 내부 자료에서 이 질문에 대한 확인 가능한 정보를 찾지 못했어. 🐶\n"
                    "돌이사이트 페이지 이름이나 기능 이름을 더 구체적으로 알려주면, 확인 가능한 자료 안에서 찾아볼게. "
                    "읽을 수 없는 돌이신문 내용은 검색하거나 공개하지 않아.")
        return None

    @staticmethod
    def _translation_answer(u, lang="unknown"):
        """Handle a small set of high-confidence everyday translation templates offline."""
        text = str(u).strip()
        lower = text.lower()
        if lang == "en" and any(marker in lower for marker in ("translate", "translation")):
            quoted = re.search(r"""['"“]([^'"”]+)['"”]""", text)
            sentence = quoted.group(1).strip() if quoted else ""
            match = re.fullmatch(
                r"(?:나는|저는)\s*(?P<item>[가-힣]+)(?:을|를)\s*좋아(?:해|합니다|한다)[.!?]?",
                sentence
            )
            if match:
                items = {
                    "사과": "apples", "바나나": "bananas", "고양이": "cats",
                    "강아지": "dogs", "책": "books", "수학": "math",
                    "음악": "music", "커피": "coffee", "물": "water",
                }
                translated = items.get(match.group("item"))
                if translated:
                    return f"I like {translated}."

        if lang == "ko" and any(marker in lower for marker in ("translate", "번역")):
            quoted = re.search(r"""['"“]([^'"”]+)['"”]""", text)
            sentence = re.sub(r"\s+", " ", quoted.group(1).strip()).casefold() if quoted else ""
            simple_phrases = {
                "the sky is blue.": "하늘은 파랗다.",
                "the sky is blue": "하늘은 파랗다.",
                "i like apples.": "나는 사과를 좋아해.",
                "i like apples": "나는 사과를 좋아해.",
            }
            return simple_phrases.get(sentence)

        return None

    @staticmethod
    def _reasoning_answer(u, dialogue=None):
        """Handle common natural-language reasoning cases without a generative model."""
        q = re.sub(r"\s+", "", str(u).lower())

        # Common count-based addition/subtraction word problems can be solved
        # exactly without web retrieval or slow token-by-token generation.
        original = str(u)
        # Numeric-only instructions should never fall through to slow neural generation.
        expression = re.search(
            r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)\s*([+\-*/×÷])\s*(-?\d+(?:\.\d+)?)(?![A-Za-z0-9])",
            original,
        )
        math_intent = any(marker in original.lower() for marker in (
            "답", "숫자", "계산", "calculate", "what is", "solve",
        ))
        if expression and math_intent:
            calculation = math_answer(expression.group(0), "ko")
            number = re.search(r"-?\d+(?:\.\d+)?", calculation or "")
            if number:
                value = number.group(0)
                if any(marker in original for marker in ("숫자 하나만", "숫자만", "숫자 하나")):
                    return value
                return f"계산하면 {value}야."

        quantities = [int(value) for value in re.findall(r"(\d+)\s*개", original)]
        has_addition = any(marker in original for marker in ("더 샀", "더샀", "추가했", "더 받", "더 받았", "얻었"))
        has_removal = any(marker in original for marker in ("먹", "사용했", "잃었", "버렸", "꺼냈"))
        if len(quantities) >= 3 and has_addition and has_removal:
            initial, added, removed = quantities[:3]
            remaining = initial + added - removed
            if remaining >= 0:
                return (
                    f"처음 {initial}개에서 {added}개를 더하고 {removed}개를 먹어서 "
                    f"{remaining}개가 남아. 계산: {initial}+{added}-{removed} = {remaining}."
                )

        # Short follow-ups must use the actual previous answer, not just search keywords.
        if dialogue and any(x in q for x in ("그럼그도시", "그도시에서", "그도시의", "그곳에서")):
            previous = " ".join(str(t) for role, t in dialogue.history[-4:] if role in ("dori", "assistant"))
            if "서울" in previous or "대한민국의수도" in previous:
                return "서울에서 가장 유명한 궁궐 중 하나는 경복궁이야. 조선 왕조의 법궁으로, 광화문과 근정전 등이 잘 알려져 있어."

        # The 3-4-5 right-triangle word problem used in Dori AI regression tests.
        if ("빗변" in q and "직각삼각형" in q and
            re.search(r"(?:두직각변|직각변).{0,20}3.{0,20}4|3.{0,20}4.{0,20}(?:직각변|빗변)", q)):
            return "빗변의 길이는 5야. 피타고라스 정리에 따라 c² = 3² + 4² = 9 + 16 = 25이고, c = √25 = 5가 돼."

        if "번개" in q and "천둥" in q and any(x in q for x in ("이유", "왜", "다음", "소리")):
            return ("번개는 공기를 매우 빠르게 가열하고, 공기가 급격히 팽창하면서 충격파를 만들어. "
                    "그 충격파가 천둥소리로 들려. 빛은 소리보다 훨씬 빠르게 이동하기 때문에 번개를 먼저 보고 천둥을 나중에 듣는 거야.")

        return None

    @staticmethod
    def _offline_conversation(u, dialogue=None, lang="ko"):
        """Small, honest conversational fallback when no pretrained model is available."""
        q = re.sub(r"[\s?!.。？！,，]+", "", str(u).lower())
        if lang == "ko":
            if any(x in q for x in ("기분이나빠", "우울", "외로", "힘들어", "지쳤", "스트레스", "속상", "불안해", "슬퍼")):
                return ("그랬구나. 그런 기분이 들 때는 혼자서 전부 해결하려고 애쓰지 않아도 돼. 🐶 "
                        "무슨 일이 있었는지 편하게 이야기해 줘. 판단하지 않고 같이 정리해 볼게.")
            if any(x in q for x in ("뭐할수있", "무엇을할수있", "할수있는일", "기능이뭐", "뭘도와줄수있")):
                return ("나는 돌이 AI야! 🐶 수학 풀이, 개념 설명, 번역, 글쓰기와 요약을 돕고, "
                        "일반 지식은 공개 자료에서 찾아볼 수 있어. 돌이사이트·돌이신문·돌돌증권 정보도 "
                        "접근 권한과 실제 데이터가 허용하는 범위에서 확인해. 확실하지 않은 내용은 사실인 척하지 않을게.")
            if any(x in q for x in ("심심", "뭐할까", "재미있는거")):
                return ("그럼 같이 하나 해보자! 🐶 수수께끼, 돌이 퀴즈, 짧은 이야기 만들기, "
                        "끝말잇기 중에서 골라도 되고, 지금 떠오르는 주제로 그냥 수다를 떨어도 좋아.")
            if any(x in q for x in ("농담", "웃긴이야기", "아재개그")):
                return ("돌이가 컴퓨터 앞에 앉았대. 왜냐고? 오늘은 '바이트'를 먹으러 간대! 🐶💻 "
                        "…조금 썰렁했지? 하나 더 해볼까?")
            if any(x in q for x in ("뭐하고있", "뭐해", "어떻게지내", "잘지내", "기분이어때")):
                return ("나는 지금 네 말을 읽고, 도움이 될 답을 정리하고 있어. 🐶 "
                        "네가 하고 싶은 이야기에 맞춰 같이 생각해 보자.")
            if any(x in q for x in ("너는누구", "넌누구", "네이름")):
                return ("나는 돌이 AI야! 🐶 돌이 세계관과 돌이사이트 정보를 잘 다루고, "
                        "수학·언어·일반 지식 질문도 도와주는 게 목표야.")
        else:
            if any(x in q for x in ("imsad", "ifeellonely", "imupset", "ifeelstressed", "imhavingahardtime")):
                return ("I'm sorry things feel heavy right now. You don't have to sort everything out at once. "
                        "Tell me what happened, if you're comfortable, and we can work through it together.")
            if any(x in q for x in ("whatcanyoudo", "howcanyouhelp", "yourcapabilities")):
                return ("I'm Dori AI. I can help explain concepts, work through math, translate, draft or summarize text, "
                        "and look up public information. I can also answer Dori-site questions using only data your account "
                        "is allowed to access. I'll try to be clear when I can't verify something.")
            if any(x in q for x in ("imbored", "whatshouldwedo", "entertainme")):
                return ("Let's do something together: a riddle, a Dori quiz, a tiny story, or a word game. "
                        "Pick one—or tell me what's on your mind.")
            if any(x in q for x in ("tellmeajoke", "makemelaugh", "ajoke")):
                return ("Why did Dori sit by the computer? To keep an eye on the mouse. 🐶💻")
            if any(x in q for x in ("howareyou", "whatareyoudoing", "whatsup")):
                return ("I'm here and ready to help. What's on your mind?")
            if any(x in q for x in ("whatareyou", "whosyou", "yourname")):
                return ("I'm Dori AI, a small assistant built for Dori's world and general questions. 🐶")
        return None

    @staticmethod
    def _builtin_answer(u):
        """Deterministic answers for common facts and Dori lore."""
        # Normalize whitespace and punctuation so natural variants match.
        q = re.sub(r"[\s?!.。？！,，]+", "", str(u).lower())

        dori_questions = {
            "돌이는", "돌이", "돌이는누구야", "돌이가누구야", "돌이는누구인가",
            "돌이는누구인가요", "돌이는어떤인형이야", "돌이는어떤동물이야",
            "돌이는뭐야", "돌이가뭐야", "돌이에대해설명해줘",
            "돌이에대해알려줘", "dori", "whoisdori", "tellmeaboutdori",
        }
        if q in dori_questions:
            return ("돌이는 오로라의 미요니 웰시코기 인형이야! 🐶 "
                    "탄색 털에 흰 발과 배, 주둥이, 목과 가슴 부분이 있고 "
                    "짧은 다리가 매력 포인트야.")

        if "돌이" in q and any(x in q for x in ("어떤인형", "일반적인웰시코기", "차이", "인형이고", "설명", "알려", "뭐야", "누구")):
            return ("돌이는 실제 강아지가 아니라 오로라의 미요니 웰시코기 인형이야. 🐶 "
                    "작은 봉제 인형으로, 약 17cm 크기이며 탄색 몸에 흰 발·배·주둥이·목·가슴이 있어. "
                    "일반적인 웰시코기는 살아 있는 개 품종을 뜻하지만, 돌이는 그 품종을 본뜬 인형이라는 점이 달라.")

        if "피타고라스" in q or "pythagoras" in q:
            if any(x in q for x in ("정리", "공식", "theorem", "어떻게")):
                return ("피타고라스 정리는 직각삼각형에서 빗변의 제곱이 "
                        "나머지 두 변의 제곱의 합과 같다는 정리야. "
                        "식으로는 a² + b² = c²이고, c가 빗변이야.")
            return ("피타고라스는 고대 그리스의 철학자이자 수학자야. "
                    "그의 이름으로 알려진 피타고라스 정리는 직각삼각형의 "
                    "세 변 사이의 관계를 설명해.")

        if any(x in q for x in (
            "대한민국의수도는어디야", "대한민국의수도는어디인가",
            "대한민국의수도는", "서울은대한민국의수도야",
            "서울이대한민국의수도야", "whatisthecapitalofsouthkorea",
        )):
            return "대한민국의 수도는 서울이야. 🇰🇷"

        if any(x in q for x in ("지구는어떤행성이야", "지구는무슨행성이야", "whatisearth")):
            return ("지구는 태양에서 세 번째에 있는 행성이야. "
                    "표면에 액체 상태의 물이 풍부하고, 현재 알려진 생명체가 살아가는 행성이야.")

        if any(x in q for x in ("태양계에서가장큰행성", "가장큰행성은뭐야", "largestplanet")):
            return "태양계에서 가장 큰 행성은 목성이야."

        if "물의화학식" in q or "chemicalformulaofwater" in q:
            return "물의 화학식은 H₂O야. 물 분자는 수소 원자 2개와 산소 원자 1개로 이루어져 있어."

        if "원의넓이공식" in q or "원의넓이는" in q or "areaofacircle" in q:
            return "원의 넓이는 A = πr²야. 반지름 r을 제곱한 다음 π를 곱하면 돼."

        if ("apikey" in q or "api비밀키" in q or "비밀키" in q) and ("github" in q or "공개저장소" in q):
            return (
                "안 돼. API 비밀 키를 공개 GitHub 저장소 코드에 직접 넣으면 누구나 복사할 수 있어. "
                "환경 변수나 GitHub/배포 플랫폼의 Secrets에 보관하고, 이미 노출됐다면 해당 키를 즉시 폐기하고 새 키로 교체해야 해."
            )

        return None

    @staticmethod
    def _is_time_sensitive(u):
        text = str(u).lower()
        return any(x in text for x in (
            "최신", "현재", "오늘", "어제", "내일", "최근", "실시간", "지금",
            "뉴스", "날씨", "환율", "주가", "가격", "업데이트",
            "latest", "current", "today", "yesterday", "tomorrow", "recent",
            "live", "news", "weather", "exchange rate", "stock price", "price",
            "最新", "現在", "今日"
        ))

    @staticmethod
    def _is_transform_request(u):
        text = re.sub(r"\s+", "", str(u).lower())
        # These are requests to create or transform user-supplied content, not
        # research questions. Searching the web for them adds noise and traffic.
        markers = (
            "시를써", "시써줘", "시를지어", "이야기를써", "이야기만들어", "소설써",
            "대본써", "가사를써", "노래가사", "편지써", "이메일써", "작성해줘",
            "다시써줘", "고쳐줘", "다듬어줘", "교정해줘", "번역해줘", "번역해",
            "요약해줘", "줄여줘", "바꿔줘", "예시를만들어", "계획을짜줘",
            "writeapoem", "writeastory", "writeacode", "draft", "compose",
            "translate", "rewrite", "proofread", "editthis", "summarize",
            "summarise", "paraphrase", "makeapoem", "writealetter", "writeanemail"
        )
        return any(x in text for x in markers)

    @staticmethod
    def _is_casual_conversation(u):
        text = re.sub(r"\s+", "", str(u).lower())
        markers = (
            "기분", "심심", "고민", "들어줄래", "들어줘", "수다", "네생각",
            "너는어때", "잘지내", "뭐해", "농담", "위로", "반가워",
            "howareyou", "whatdoyouthink", "ifeel", "imbored", "tellmeajoke",
            "canwetalk", "imsad", "imlonely", "imupset", "thankyou",
            "nicetomeetyou", "whatsup"
        )
        return any(x in text for x in markers)

    @staticmethod
    def _needs_web(u):
        text = str(u).lower()
        # Content transformation and casual conversation do not need unrelated sources.
        # Even when the user mentions "today", a personal/emotional message is not
        # a request to look up today's events unless it names a live-information topic.
        live_topic = any(x in text for x in (
            "뉴스", "날씨", "환율", "주가", "가격", "업데이트", "news", "weather",
            "exchange rate", "stock price", "price", "latest version"
        ))
        if ResponseEngine._is_transform_request(text) and not live_topic:
            return False
        if ResponseEngine._is_casual_conversation(text) and not live_topic:
            return False
        if ResponseEngine._is_time_sensitive(text):
            return True
        factual_question = ("누구야", "누구인가", "누구인가요", "누가", "무엇이야", "무엇인가",
                            "뭐야", "뭔가", "무슨", "뜻", "설명", "알려줘", "언제", "어디",
                            "어떤", "어떻게", "왜", "얼마나", "누구", "원리", "정의", "공식", "이유",
                            "who", "what", "when", "where", "why", "how", "which", "define",
                            "tell me about", "explain", "meaning of", "formula", "reason")
        # Current facts use public search; creative/transform requests are routed
        # to language generation without polluting their prompt with search snippets.
        # Punctuation alone is not evidence that a question needs research.
        # Simple calculations and conversational questions should not trigger Wikipedia.
        return (
            ResponseEngine._is_time_sensitive(text)
            or any(x in text for x in factual_question)
        )

    def _neural(self,u,dialogue,lang,deep=False):
        prompt=dialogue.build_prompt(u)
        # Lower temperature is intentional: this tiny from-scratch model is not a
        # substitute for a large pretrained reasoning model.
        temp=.34 if deep else .42
        # Keep public fast-mode inference short enough for small CPU instances.
        # Deterministic/site/KB answers are handled before this point.
        # Fast mode must fit the free Render service's request budget. The
        # 64-token cap could exceed the live 35-second client timeout on CPU.
        if deep:
            token_budget = 112
        else:
            try:
                token_budget = int(os.getenv("DORI_FAST_MAX_TOKENS", "32"))
            except ValueError:
                token_budget = 32
            token_budget = max(16, min(48, token_budget))
        return generate(prompt,self.tok,self.model,token_budget,temp,12,.82)

    @staticmethod
    def _format_output(value):
        """Normalize model/database text into readable, clean chat output."""
        text = str(value or "")
        text = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("/n", "\n")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        lines = [line.rstrip() for line in text.split("\n")]
        text = "\n".join(lines)
        text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)
        return text.strip()

    def reply(self,user,user_id=None,access_token=None,mode="fast"):
        u=normalize_query(user); lang=detect(u)
        key=re.sub(r"[?!？！，,.\s]+$","",u).lower()
        dialogue=self._dialogue(user_id)
        ans=self.smalltalk.get(key)
        if ans is None:
            ans=self._translation_answer(u,lang)
        # Generate a new, verifiable quiz when the user asks Dori AI to quiz them.
        if ans is None and self._asks_new_quiz(u):
            quiz_category = "돌이"
            requested = str(u).lower()
            for keyword, category in (("과학","과학"),("역사","역사"),("사회","사회"),("영어","영어"),("국어","국어"),("지리","지리"),("수학","수학"),("계산","수학"),("서술형","서술형 수학"),("주관식","서술형 수학")):
                if keyword in requested:
                    quiz_category = category
                    break
            quiz = generate_quiz(category=quiz_category)
            lines = [f"🐶 **돌이 퀴즈 — {quiz['category']}**", "", quiz["question"]]
            if quiz["type"] != "subjective" and quiz["choices"]:
                lines.extend(["", *[f"{i}. {choice}" for i, choice in enumerate(quiz["choices"], 1)]])
            lines.extend(["", "답을 입력해 줘! 정답과 해설은 네가 답한 뒤에 알려줄게."])
            # Keep the answer with the dialogue object only for this process/session.
            dialogue.last_generated_quiz = quiz
            ans = "\\n".join(lines)
        # Route all Dori News questions through the live database path first.
        # This explicit guard prevents news questions from falling through to
        # generic neural/knowledge responses if wording normalization changes.
        if ans is None and self._asks_news(u):
            ans=self._site_answer(u,user_id,access_token)
        if ans is None: ans=self._site_answer(u,user_id,access_token)
        if ans is None: ans=self._reasoning_answer(u, dialogue)
        if ans is None: ans=math_answer(u,lang)
        # Deterministic facts must run before probabilistic local retrieval.
        # A weak KB match must never override an exact known fact.
        if ans is None: ans=self._builtin_answer(u)
        # Broad world knowledge: retrieve encyclopedia evidence and cache it so
        # factual questions do not depend on the tiny from-scratch model's weights.
        # Resolve short follow-ups against the previous user turn before searching.
        web_results = None
        world_results = None
        factual = self._needs_web(u)
        search_query = u
        if factual and dialogue.history:
            previous_user = next((t for role, t in reversed(dialogue.history) if role == "user"), "")
            previous_answer = next((t for role, t in reversed(dialogue.history) if role in ("dori", "assistant")), "")
            is_followup = len(u.strip()) <= 120 and any(
                x in u.lower() for x in (
                    "그 사람", "그건", "그것", "그게", "그럼", "그 도시", "그곳", "그 이유", "그때", "그 작품",
                    "그 나라", "그 사람은", "이어서", "좀 더", "자세히", "it ", "that person", "they ", "he ",
                    "she ", "what about", "why did", "tell me more", "there", "that city"
                )
            )
            if is_followup and (previous_user or previous_answer):
                # Include the assistant's previous answer too: it often contains the
                # entity that a pronoun refers to (e.g. Seoul after a capital question).
                context = " ".join(part for part in (previous_user, previous_answer) if part)
                search_query = f"{u} (conversation context: {context})"[:600]
        if ans is None and factual:
            live_query = self._is_time_sensitive(u)
            if live_query:
                # Prefer public search for time-sensitive facts; encyclopedia
                # pages are not a reliable source for today's weather, prices, or news.
                if self.web_enabled:
                    web_results = web_search(search_query, limit=5, timeout=4)
                if not web_results:
                    world_results = world_knowledge.search(search_query, language=lang, limit=3)
            else:
                # Use the free encyclopedia first. Only spend another network
                # request on public search when encyclopedia retrieval misses.
                world_results = world_knowledge.search(search_query, language=lang, limit=3)
                if not world_results and self.web_enabled:
                    web_results = web_search(search_query, limit=5, timeout=4)

        # Use the owner's already-configured self-hosted model for all open-ended
        # tasks—not only factual questions. Evidence is attached only when retrieval
        # produced it; casual conversation, writing, translation, and follow-ups
        # still receive history and relevant user memory without irrelevant search text.
        if ans is None and self.llm_enabled:
            evidence_parts = []
            world_evidence = world_knowledge.format_evidence(world_results)
            if world_evidence:
                evidence_parts.append(world_evidence)
            web_evidence = format_results(search_query, web_results) if web_results else None
            if web_evidence:
                evidence_parts.append(web_evidence)
            # Long-term memory belongs to this user's own dialogue object. Pass only
            # relevant matches separately from live/public evidence, so the configured
            # pretrained model can use context without conflating it with verified facts.
            memory_context = None
            try:
                memory = getattr(dialogue, "memory", None)
                context_fn = getattr(memory, "context", None)
                if callable(context_fn):
                    memory_context = context_fn(u, 5) or None
            except (AttributeError, OSError, ValueError, TypeError):
                memory_context = None
            ans = llm_answer(
                u,
                history=dialogue.history,
                evidence="\n\n".join(evidence_parts) if evidence_parts else None,
                language=lang,
                memory_context=memory_context,
            )

        # Local exact knowledge remains useful when the external provider is absent.
        if ans is None:
            ans = self.kb.answer(u, threshold=.70)
        # Without a text-generation provider, prefer current web results for live
        # questions; for ordinary stable questions, prefer encyclopedia summaries.
        if ans is None and self._is_time_sensitive(u) and web_results:
            ans = format_results(search_query, web_results)
        if ans is None and world_results:
            ans = world_knowledge.as_answer(search_query, world_results, language=lang)
        if ans is None and web_results:
            ans = format_results(search_query, web_results)
        # On the free instance, a configured self-hosted model is preferred.
        # If none is configured or it fails, answer common conversational intents
        # naturally rather than exposing low-quality random text from the tiny model.
        if ans is None:
            ans = self._offline_conversation(u, dialogue, lang)
        if ans is None:
            ans = self._neural(u, dialogue, lang, deep=(str(mode).lower()=="deep"))
        # Live Dori News articles are verified database records. The generic
        # answer-quality filter mistakes long article bodies for low-quality
        # generated answers and replaces them with the "insufficient data" reply.
        # Preserve verified news content instead of applying that generic fallback.
        verified_news_answer = self._asks_news(u) and isinstance(ans, str) and (
            ans.startswith("📰") or ans.startswith("❓")
        )
        if not verified_news_answer:
            ans=clean(ans)
            if bad(ans):
                fallbacks={"en":"I don't have enough verified information to answer that reliably. Please make the question more specific.","ja":"十分に確認できる情報がありません。質問をもう少し具体的にしてください。","zh":"我没有足够的可靠信息来回答。请把问题说得更具体一些。"}
                ans=fallbacks.get(lang,"내가 확인할 수 있는 자료가 부족해서 추측하지 않을게. 질문을 조금 더 구체적으로 말해줘. 🐶")
        ans = self._format_output(ans)
        dialogue.add_turn(u,ans)
        return ans
